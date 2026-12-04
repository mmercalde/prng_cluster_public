# READY s90d-random-screen: the random sampler through the Step 1 cheap-screen path

Agent: s90d-random-screen (Team Alpha build agent). Worktree base: `f66b534`. Everything is
uncommitted. No commit, no push, no pipeline, no relay, no GPU, no rig, no real draws.

Owner, 2026-12-03 21:12 (as quoted in the task): "Bayesian for the first run, and wire random in
alongside it." Selfplay intent: "Monte Carlo=a large number of random plays".

## Prior record

### Searches run (from the worktree, at f66b534)

1. `git log --oneline -S"--derived-anchor-domain is refused with" -- window_optimizer.py`
2. `git log --oneline -S"strategy', 'bayesian') != 'bayesian'" -- window_optimizer.py window_optimizer_bayesian.py`
3. `git grep -n -i "bayesian only|bayesian-only|strategy random|--strategy" -- docs/`, filtered for anchor/screen/random/derived
4. `git grep -l -i "random.*screen|screen.*random|optuna_random_control" -- docs`
5. `git grep -n -i -E "optuna_random_control|RandomSampler|random sampler|random screen|step1.sampler"` over
   `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
   docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
6. `git grep -l "step1-objective|step1_objective" -- tests scripts utils parameter_registry.py agents`
   (are the screen keys in the registry or manifest?)
7. Code reads: `window_optimizer.py:545-610, 1698-1712, 2005-2085, 2231-2320`;
   `window_optimizer_bayesian.py:370-500, 770-830, 965-1050`;
   `window_optimizer_integration_final.py:2716-2900, 3655-3810`; `utils/step1_search_ledger.py:285-305`.

### What already decides, schedules or records the subject

| Item | Record | Label |
|---|---|---|
| Why Brief II is bayesian-only | Added in `bd5eb56` (search 1 and 2: the only commit). The design lists the edge without a separate reason: `docs/drafts/anchor_v1/STATUS_AND_PLAN_ANCHOR.md:209`, `docs/drafts/anchor_v1/X-WINDOW-ANCHOR-II_R1_ALPHA_REVIEW_REQUEST_derived_anchor_domain.md:58`. The code gives the reason: `window_optimizer_integration_final.py:2858-2859` (before this change) "strategy ... does not use the Optuna objective". The derived anchor is sampled inside the Optuna study body (`window_optimizer_bayesian.py:536-561`). The legacy `RandomSearch` samples with `bounds.random_config()` outside Optuna (`window_optimizer.py:397-433`), so the anchor domain could never reach it. | ALREADY RECORDED |
| How `--strategy random` is treated today | It fails closed with `WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED` (S178 P0-2: `window_optimizer.py:545-610`, CLI at `:2013-2017`), because `RandomSearch.search` does not accept the kwargs `optimize()` forwards. Recorded: `docs/CHAPTER_1_AUDIT_v1.md:174` (C-3), `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1368,1487`, `docs/SESSION_CHANGELOG_20260731_S178.md:43`. Guarded by the `tests/test_chapter1_p0_corrections.py` mutant M2 "re-permit --strategy random". Grid and evolutionary are gated by the same rule, "GATED, NOT deleted". | ALREADY RECORDED; not changed |
| The existing random sampler | `OptunaRandomSearch` and `SAMPLER_ENTRYPOINTS` (S184 bounded Phase 6 section 4): `window_optimizer_bayesian.py:1003-1052` (before the change, `:999-1047`). Same study body as TPE; only the sampler differs. Autonomous selection is not approved; the operator selects it. `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:976-990`; `docs/TEAM_ALPHA_BOUNDED_PHASE_6_SUBMISSION.md:349`; `tests/phase6/sampler_control_arm.py`. | ALREADY RECORDED |
| Label check before the study | `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1006-1010`: "Sampler provenance is unverified ... a fail-before-study guard is required before direct use of the neutral core or registration of a third sampler. Open, tracked in the project-facts skill section 2.9." | ALREADY RECORDED as open; **this build implements that guard** (task item 3) |
| The random screen is refused as landed | `docs/TODO_CONSOLIDATED.md:85`; `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md:147,202`; Beta `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:25` (Q3 OBJECTION) and `:45`: "If uniform random is required, connect the existing `OptunaRandomSearch` through the screened launch path and prove both arms before use." | ALREADY RECORDED; this build is that connection |
| TPE vs random is not certified | `docs/BACKLOG.md:71-92` section 3; `docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md` section 11.4; `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1012-1015`; `docs/TODO_CONSOLIDATED.md:303`. The RandomSampler arm is non-certifying, and TPE stays the default by status quo. | ALREADY RECORDED; unchanged. A random screen run is development evidence only |
| Screen keys outside WATCHER | `step1_objective` and `screen_config` are in neither the manifest nor the registry (search 6; `docs/TODO_CONSOLIDATED.md:85`, Q3 open) | ALREADY RECORDED; the new keys follow the same rule |
| Step 1 search record carries no sampler class | `utils/step1_search_ledger.py:299-300`: `"sampler": {"strategy": final_params.get("strategy"), "n_parallel": ...}` | NEW as a consequence: a random chunk under a Step 1 search would be recorded as `bayesian`, so it is refused (see Open points) |
| The flag `--step1-sampler` | none found | NEW |

### Not searched

The host outside this worktree, ser8 archives, the private repository, and project files that
are not in the repository (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).
`logs/e2e_session/OWNER_RULING_*` is git-ignored and was not read. The owner quote above comes
from the task text, not from a ruling file.

## What changed (file:line, after the change)

The design: the `--strategy bayesian` route stays the only study route. A new operator flag,
`--step1-sampler`, chooses which existing Optuna entrypoint runs inside it. The default
`optuna_bayesian` changes nothing. `optuna_random_control` swaps in `OptunaRandomSearch`.
`--strategy random` keeps failing closed, and grid and evolutionary are untouched (task item 4;
G-DEFAULT-WIRING checks `STRATEGY_CLASSES['random'] is RandomSearch`).

| File:line | Change | Before-commit review class |
|---|---|---|
| `utils/step1_sampler.py` (new, 116 lines) | `validate_step1_sampler`: random needs an explicit int seed >= 0; a seed with the default is refused, not ignored. `step1_sampler_refusals`: random only with a screen objective, `--strategy bayesian`, no `--resume-study`, no `--step1-search-id`, no `--config-file`. `build_sampler_entrypoint`: default returns the inner object itself; random builds `OptunaRandomSearch` with the same pruning and `n_parallel`. `check_sampler_label`: a known label must match its sampler class and carry `sampler_class`, and any recorded `sampler_class` must equal the object's class. | **Yes**: Step 1 launch path (validator and entrypoint construction) |
| `window_optimizer_bayesian.py:492-495` | `run_optimization` calls `check_sampler_label` first, before storage lookup and before `create_study`/`load_study` | **Yes**: the study body every Step 1 run uses |
| `window_optimizer.py:877-878` | `run_bayesian_optimization` gains keyword-only `step1_sampler='optuna_bayesian'`, `step1_sampler_seed=None` (hop 2) | Yes (launch path) |
| `window_optimizer.py:955-965` | hop 2 validator and refusals, after the existing validators and before `_step1_dataset_precheck` and the coordinator | **Yes** |
| `window_optimizer.py:1143-1145` | forwarded to `optimize_window` only inside `**({...} if step1_sampler != 'optuna_bayesian' else {})` | **Yes** |
| `window_optimizer.py:1212-1216` | `optimal_config['step1_sampler']` = the study's sampler record, written only when not the default | Yes |
| `window_optimizer.py:1908-1918` | argparse `--step1-sampler {optuna_bayesian, optuna_random_control}` (default `optuna_bayesian`) and `--step1-sampler-seed` | Yes |
| `window_optimizer.py:2118-2137` | CLI refusals, placed after the Brief II and screen refusals and before execution-set resolution | **Yes** |
| `window_optimizer.py:2327-2331` | CLI to `run_bayesian_optimization`, conditional dict only | **Yes** |
| `window_optimizer_integration_final.py:2743-2744` | `optimize_window` gains the two parameters, placed before `rule_a_cap` (C-B7 pins `rule_a_cap` as the last parameter) | Yes |
| `window_optimizer_integration_final.py:2896-2908` | hop 3 validator and refusals, right after the screen validation, before any run context, optimizer or study | **Yes** |
| `window_optimizer_integration_final.py:3764-3774` | the swap `strategy.optuna_search = OptunaRandomSearch(...)`, guarded by `if _s1_sampler != 'optuna_bayesian'`. It comes after every Brief II and screen refusal (domain resolve, holdout guard, screen plan with its reserved confirmation blocks and the repeated date+session refusal). It fails closed if no screen plan was resolved. | **Yes** |
| `window_optimizer_integration_final.py:3821-3827` | after the search: the study's record must name the requested sampler and seed, else refused before the results are attached and saved | **Yes** |
| `tests/test_step1_random_screen.py` (new, 859 lines) | gates and mutants, below | no (test) |

Every refusal of the screen and of Brief II still applies under random, by construction: a
random run needs a screen objective (`utils/step1_sampler.py:64-66`). A screen objective needs
`--derived-anchor-domain` and `--anchor-holdout-guard` (`window_optimizer.py:2110-2117`).
Brief II refuses `--config-file`, non-RANGE-MINER routes, `--strategy` other than bayesian,
`--n-parallel` other than 1, and `--resume-checkpoint` (`window_optimizer.py:2090-2109`;
`window_optimizer_integration_final.py:2854-2871`). The random sampler draws the anchor through
the same `suggest_int('offset', _ad_lo, _ad_hi)` over the same hooked domain
(`window_optimizer_bayesian.py:561`), so the reserved-block hook applies unchanged.

## Tests

`tests/test_step1_random_screen.py`. CPU, stub sieve objective, the screen suite's synthetic
fixture (2,000 rows; split 1,600; confirmation block [1600, 2000)). Final run:
**GATES 11/11, MUTANTS 12/12 DETECTED** (applied, executed, credited assertion reached),
COMPLETION SENTINEL PASS, wall 1:18.6, peak RSS 557 MB
(`docs/drafts/item6_v1/s90d_logs/test_step1_random_screen_final.log`, sha256 prefix 9cd210f1b77df8e3).

| Gate | What it proves |
|---|---|
| G-LABEL | TPE labelled random, random labelled bayesian, a forged `sampler_class`, and a known label with no class are all refused. Every existing caller's shape passes (`{"strategy": "t"}`, `d6_2_gate_control`). `run_optimization` refuses before any `create_study`/`load_study` call (both patched to record and stop) and writes no study file (task item 3) |
| G-RANDOM-ARM | the random entrypoint is `OptunaRandomSearch` with pruning and n_parallel carried. The result and the record say `optuna_random_control`, `RandomSampler`, seed 4242, `n_startup_trials None`. All 20 trials complete, inside the window bounds, and inside the hooked anchor domain. Every selection block ends at or before the reserved confirmation start. The same seed gives the same trials; another seed differs. The parameter space (names, distributions, and the anchor distribution per window and session) equals the TPE route's over the same bounds (task item 1) |
| G-RANDOM-RESERVED | under random, an anchor domain without the screen hook draws a trial whose selection block reaches the reserved region, and that trial is refused (`Step1ScreenError`, observed: block [1561, 1661) ends after selection_end_max 1600) |
| G-PLAN-REFUSALS | screen plan refusals: a confirmation block before selection_end_max, and a repeated (date, session) |
| G-ORDER | AST of `optimize_window`: one validator call, before the run context, `WindowOptimizer`, the screen plan build and the domain resolve. One swap: after `_s1o_load`, `_s1o_build` and `_wad_resolve`, before `optimizer.optimize`, inside a top-level `if _s1_sampler != 'optuna_bayesian'` that first refuses when the screen plan is missing |
| G-HOP2 | `run_bayesian_optimization` signature; refusals before the dataset precheck: no seed, bool seed, a seed with the default, not a screen, `resume_study`, `step1_search_id`, `strategy_name='random'`, an unknown sampler name. Valid random, valid bayesian screen and the default all reach the precheck sentinel |
| G-HOP3 | `MultiGPUCoordinator.optimize_window` with a stand-in `self`, under random: no seed, not a screen, `resume_study`, `strategy_name='grid'`, `n_parallel=2`, `resume_checkpoint`, and the holdout guard off are each refused with their own message. Valid random and valid default runs pass every refusal and stop at the run-context sentinel |
| G-CLI | 12 refusal argvs under random (not a screen, guard, screen config, n-parallel, resume-checkpoint, config-file, route, `--strategy random`, no seed, seed with the default, resume-study, step1-search-id), plus positive controls: valid random and valid bayesian screen argvs pass every refusal |
| G-DEFAULT-OBJ | pristine `f66b534` `window_optimizer.py` + `window_optimizer_bayesian.py` against live, in separate processes, seeded TPE: the default study and the bayesian screen study have identical trials, user-attr keys, best score and sampler record |
| G-DEFAULT-CLI | 6 existing refusal argvs: same rc and error line from pristine `f66b534` and live; the valid bayesian screen argv reaches the same stop in both |
| G-DEFAULT-WIRING | default build returns the inner object itself; at both hops the kwargs travel only inside the non-default conditional dict; `optimal_config['step1_sampler']` only when not the default; manifest untouched; `STRATEGY_CLASSES['random']` still `RandomSearch` |

Mutants R1-R12: label class check off (R1); `run_optimization` check removed (R2); not-screen
refusal off in utils (R3) and in hop 3 (R8); seed requirement off (R4); random silently built as
TPE (R5); resume refusal off (R6); swap guard made unconditional (R7); CLI refusal off (R9); TPE
`multivariate` flipped on the default path (R10, proves G-DEFAULT-OBJ is not vacuous); an existing
CLI message changed (R11, same for G-DEFAULT-CLI); a second swap moved before the plan (R12).

**CLI safety.** The CLI gates run `window_optimizer.py` through a wrapper that replaces
`execution_set.resolve_execution_set` with an exit 97. That function is the first step after the
argv refusals (`window_optimizer.py:2161-2202`). An argv or mutant that passes every refusal
therefore stops on this box. I added this after two runs went further than intended:

- My own probe of a fully valid argv, before the test existed.
- Run 1's mutant R9, the CLI refusal removed (`s90d_logs/test_step1_random_screen_run1_9of12.log`).

Both went on to resolve the execution set (config read and `socket.gethostname()`;
`execution_set.py` has no subprocess or ssh) and stopped at P0.5 dataset pointer resolution,
which is a local `os.path.exists` (`miner/dataset_authority.py:567-571`). That is before the
per-node ssh verification (`:722-760`). By that reading no ssh was issued and no rig was
contacted; I did not trace the processes. Run 3 was 11/12 because R9 was credited to the wrong
assertion; the credit was fixed and the final run is 12/12.

### Suites I touched, run side by side, each in its own `git clone --shared` with the changed files copied in

| Suite | Result | Log (docs/drafts/item6_v1/s90d_logs/) |
|---|---|---|
| tests/test_step1_screen.py | 16/16 gates, 15/15 mutants, PASS (final code) | lane_test_step1_screen.log |
| tests/test_window_anchor_brief2.py | 18/18 gates, 12/12 mutants, PASS (final code) | lane_test_window_anchor_brief2.log |
| tests/test_s172_d6_2_checkpoint_reconciliation.py | 31/31, 25 mutants killed, PASS (final code, clone with `optuna_studies/` created) | lane_test_s172_d6_2_checkpoint_reconciliation.log |
| tests/test_step0_switches_item6c.py | 16/16 PASS (final code). The first run was 15/16: C-B7 pins `rule_a_cap` as the last `optimize_window` parameter, and my first placement broke it. Fixed by placing the new parameters before `rule_a_cap`. | lane_test_step0_switches_item6c.log; _PRE_REORDER_15of16.log |
| tests/test_miner_skip_switch.py | 32/32 gates, 48/48 mutants, PASS (run before the parameter reorder; the reorder only moves two keyword parameters) | lane_test_miner_skip_switch_pre_reorder.log |
| tests/test_step1_bayes_storage_path.py | PASS (before the reorder, same note) | lane_test_step1_bayes_storage_path_pre_reorder.log |

Environment note on d6_2: in a fresh clone with no `optuna_studies/` directory, the suite fails
G-RESUME-INTEGRATED and G-MISSING-STUDY ("unable to open database file"). Pristine HEAD fails
the same two in the same way (control_d6_2_at_HEAD_no_studies_dir.log, 29/31), so the failure
comes from the clone, not from this change. With the directory present: 31/31.

Not run: `tests/test_chapter1_p0_corrections.py`. Its clean control runs the real CLI into
`run_bayesian_optimization` and coordinator construction (`tests/test_chapter1_p0_corrections.py:303-310`),
which this task's no-fleet rule forbids. The change does not touch the `--strategy` gate it
covers. G-CLI's `CLI-strategy` case checks that `--strategy random` still gives
`WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED`. Its M2 mutant is red at HEAD for a known prior reason
(`docs/drafts/step0_repair_v1/READY_STEP0_SYNC_20261128.md:206`). Not run:
`tests/phase6/sampler_control_arm.py` (a Phase 6 harness, not touched; G-LABEL covers its label
shapes).

All logs: `docs/drafts/item6_v1/s90d_logs/SHA256SUMS`.

## Proof the default path is unchanged

- G-DEFAULT-OBJ: the study body at pristine `f66b534` and the live one give identical trials,
  user-attr keys, best score and sampler record. This holds for the default objective and for
  the bayesian screen. R10 shows the gate detects a default-path change.
- G-DEFAULT-CLI: identical rc and error line for 6 existing refusal argvs, and the same stop for
  the valid bayesian screen argv. R11 shows the gate detects a change.
- G-DEFAULT-WIRING: with the flag absent, neither call carries the new kwargs, the inner Optuna
  object is the one `BayesianOptimization` built, and the optimal config gains no key.
- The added `check_sampler_label` runs on every study. For the TPE route it passes
  (`optuna_bayesian` with `TPESampler`), and every existing in-repo caller's metadata shape
  passes (G-LABEL; the d6_2, skip-switch and storage suites, which call `run_optimization`
  directly, are green).
- The manifest, registry, WATCHER, `generate_scorer_jobs.py`, `miner/`, kernels and the
  grid/evolutionary/legacy random classes are untouched.

## Open points (for the owner and the lead)

1. **Flag name and shape.** I used `--step1-sampler optuna_bayesian|optuna_random_control` with
   `--strategy bayesian` naming the route. A launch line therefore reads
   `--strategy bayesian --step1-sampler optuna_random_control`. The alternative was re-permitting
   `--strategy random` and mapping it to Optuna. I did not take it because it changes the S178
   gate and its M2 mutant. The owner may prefer different names.
2. **Scope is screen-only.** Random is refused with `bidirectional_count`. Widening it to plain
   survivor-count runs is one line in `step1_sampler_refusals`. It was not asked for.
3. **`--step1-search-id` is refused with random.** The Step 1 search record holds only
   `{strategy, n_parallel}` (`utils/step1_search_ledger.py:299-300`), so a random chunk would be
   recorded as `bayesian`. Carrying the sampler in the search record would change the search
   digest rule and the ledger, so I left it for a separate item.
4. **`--resume-study` is refused with random.** A resumed study could hold trials another sampler
   chose.
5. **WATCHER cannot pass the new keys,** like `step1_objective`/`screen_config` (Q3 open). The
   manifest is hand-landed; no draft entry was written.
6. **Warm start.** `OptunaRandomSearch` keeps the shared warm-start rule (`run_optimization`
   enqueues an explicit or trial-history warm start when given one). With an explicit
   `--warm-start-*` pin, the first trial is the pin, not a random draw. The record still names
   RandomSampler, which chose every other trial. Whether a Monte Carlo screen should refuse pins
   is the owner's call.
7. **Hit rate.** Nothing here measures pool hit rate. The random arm is development evidence and
   non-certifying (BACKLOG section 3). Whether random-chosen windows or TPE-chosen windows hit more often
   than `k/1000` on unseen draws is a question for the walk-forward comparison Beta described
   (R2 recommendation 3), run on draws the screen did not select on.
8. **Rule kept.** I did not run a CLI argv that passes the refusals without the stub; the two
   early runs that did are described above.

## Landing file list

```
$ git status --short
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md
?? docs/drafts/item6_v1/s90d_logs/
?? tests/test_step1_random_screen.py
?? utils/step1_sampler.py

$ git diff --stat            (updated after fix pass 1)
 window_optimizer.py                   | 64 +++++++++++++++++++++++++++++++++++
 window_optimizer_bayesian.py          |  4 +++
 window_optimizer_integration_final.py | 31 +++++++++++++++++
 3 files changed, 99 insertions(+)
```

After fix pass 1 the file list is unchanged (same seven entries in `git status --short`).
`utils/step1_sampler.py` is now 178 lines and `tests/test_step1_random_screen.py` is 1280.

Code to land: the three modified files, plus `utils/step1_sampler.py` and
`tests/test_step1_random_screen.py`. Evidence (optional to land): this report and `s90d_logs/`.
Owner-hand-landed files touched: none. Before-commit review class: every row marked **Yes** in
the table above. That is Step 1 launch-path code (validators, the entrypoint swap and the
label wall in the study body) and goes to Beta before commit under the CLAUDE.md "Beta reviews"
rule.

## Fix pass 1 (s90df-fix, from attack s90dx)

Attack report: `/home/michael/.local/state/api-agents/worktrees/20261203-215035-s90dx-attack/docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md`.
Fixed: #1, #2, #3, #4, #5, #6, #7, #8, #9, #10, #11. Not fixed now, by instruction: #12 and #13. #14 asks for nothing.
Same rules as the build: no commit, no push, no pipeline, no relay, no GPU, no rig, no real
draws. Every command that could reach fleet or dataset verification ran under the test stub.

**Changed name.** The CLI options are now `--optuna-sampler` and `--optuna-sampler-seed`
(the dest is still `step1_sampler` / `step1_sampler_seed`). Where an earlier section of this
report says `--step1-sampler`, read `--optuna-sampler`. The kwargs at hop 2 and hop 3 keep
their names.

### Per finding

| # | Class | What changed (file:line) | Gate (check id) | Mutant killed |
|---|---|---|---|---|
| 1 | BREAK | `utils/step1_sampler.py:24` adds `STEP1_SAMPLER_SEED_MAX = 2**32 - 1`, the RandomSampler limit. `:50` refuses a larger seed in the one validator, so the CLI (`window_optimizer.py:2133`), hop 2 and hop 3 all refuse it before fleet or dataset verification | G-HOP2 [HOP2-seed-max]; G-HOP3 [HOP3-seed-max]; G-CLI [CLI-seed-max]. The top seed 2^32-1 is still accepted: G-CLI [CLI-valid-seed-max] reaches the stub, and G-HOP2 reaches the precheck | F1 |
| 2 | WEAK | No code change. The post-search check is now `_s1s_run_record(...)` at `window_optimizer_integration_final.py:3825` | G-OW-RANDOM [OW-post-check]: a study record with seed 12, with the default label, or with no record is refused before the save | A1 |
| 3 | WEAK | none | G-OW-RANDOM [OW-seed]: the entrypoint handed to the search carries the operator's seed 11 | A9 |
| 4 | WEAK | none | G-RANDOM-ARM [ARM-carried] (test:262-268): the inner object is built with non-default values (pruning True, n_parallel 3, n_startup 7, seed 99), so a hardcoded build differs. G-OW-RANDOM [OW-carried] adds the same check end to end | A4 |
| 5 | WEAK | `utils/step1_sampler.py:165` adds `sampler_run_record`. It refuses when the results carry no sampler record, or carry a record with another label or seed, and it never makes up a fallback. Used at `window_optimizer.py:1217` (hop 2, `optimal_config['step1_sampler']`, imported at `:958`) and at `window_optimizer_integration_final.py:3825` (hop 3, imported at `:2901`) | G-RECORD [RECORD-missing, RECORD-seed, RECORD-label, RECORD-hop2] | A7, F5 |
| 6 | WEAK | `utils/step1_sampler.py:105-162`. For a known label the object must be exactly the optuna class (`type(sampler) is optuna.samplers.X`, `:142`), so a subclass or a same-named class is refused. The random label refuses a non-int recorded seed (`:151`). The recorded seed must match the state of the sampler's own RNG before any draw, `_seed_state_matches` (`:105`): None means unseeded, an int means `RandomState(seed)` state. This applies to TPE too, so TPE seed None and seed 11 (the existing callers) still pass | G-LABEL [LABEL-unit-seed, LABEL-unit-subclass, LABEL-unit-unseeded]; [LABEL-run-opt] now also refuses RandomSampler(6) labelled with seed 5 before any study is created | F6a, F6b, F6c |
| 7 | WEAK | none | G-HOP2 [HOP2-seed-negative]; G-CLI [CLI-seed-negative] | A2 |
| 8 | WEAK | Docstring only, `utils/step1_sampler.py:61-70`. The config_file refusal is kept and is described as a backstop for direct callers: on the CLI, Brief II refuses `--config-file` first, and hops 2 and 3 do not pass it | G-RECORD [RECORD-config-file-backstop] calls the function directly | F8 (A5 shape) |
| 9 | WEAK | none | G-OW-RANDOM runs `optimize_window` under random through the argument checks, the run context (stub), the Brief II domain, the screen plan, the swap and the search (stub), up to the save (stub; nothing is written). [OW-plan-dup] and [OW-plan-conf] show that the repeated date+session refusal and the early confirmation block refusal fire under random before any search. [OW-plan-built] shows the hooked domain and the ScreenScorer | F9 (plan skipped under random) |
| 10 | WEAK | none | G-DEFAULT-OW runs the same stubbed `optimize_window` with the default sampler (a plain run and a bayesian screen run), once with pristine f66b534 copies of all three files (`window_optimizer_integration_final.py` included) and once with the live files, in separate processes. What reaches the search (strategy, entrypoint and its attributes, domain record, scorer, bounds, every forwarded kwarg including the trial-history context) and the saved results are identical | F10 (non-vacuity: `n_initial` 3 to 4) |
| 11 | NOTE | Renamed: `window_optimizer.py:1913` `--optuna-sampler`, `:1921` `--optuna-sampler-seed`. No base option starts with `--op`, and `--o` was already ambiguous at f66b534 (the `--output*` options), so no abbreviation changes | G-ABBREV captures the argparse parser of the f66b534 CLI and of the live CLI, and resolves every prefix (length 3 or more) of every base option. Every prefix that resolved to one option at base still resolves to the same option. As non-vacuity checks, the gate asserts that more than 500 prefixes resolved at base and that `--step1-s` resolved to `--step1-search-id`. On the pre-fix build it fails with `--step1-s: step1_search_id -> AMBIGUOUS` | F11 (old name restored) |

**Gates that fail on the pre-fix build.** The pre-fix code, an exact copy in the attack
worktree (`window_optimizer_bayesian.py` byte-identical, diffs checked), was run with the new
test file in a clean clone:
`s90d_logs/fix1_new_gates_on_prefix_build.log` (sha256 3d4f560f19120560). G-LABEL
[LABEL-unit-seed], G-HOP2 [HOP2-seed-max] (the BREAK), G-HOP3 [HOP3-seed-max] and G-ABBREV
[ABBREV-kept] FAIL. G-RECORD fails on the missing helper. G-CLI fails because the option name
changed. G-OW-RANDOM PASSES on the pre-fix build: findings 2, 3 and 9 were missing gates, not
wrong code. Its proof is the A1, A9 and F9 mutants.

### Final counts

`tests/test_step1_random_screen.py`: **GATES 15/15, MUTANTS 26/26 DETECTED, COMPLETION SENTINEL
PASS**. That is the build's 12 mutants (R1 retargeted to the exact-class line) plus 14 new ones:
A1, A2, A4, A7 and A9 are the attack's survivors, and F1, F5, F6a, F6b, F6c, F8, F9, F10 and F11
are one per fix. Log: `s90d_logs/fix1_suite_test_step1_random_screen.log` (sha256
aab9fc98b486e821).

Run count, stated plainly: the final suite ran twice. The first run
(`fix1_suite_test_step1_random_screen_run1_credit_fail.log`, 7467a6950ea27998) had 15/15 gates
and 24/26 mutants. Neither mutant survived; each was caught under a different check id than
the one credited:
- R4 (whole seed check off): the new upper-bound line then compared None with an int, and the
  TypeError surfaced as UNEXPECTED, not as [HOP2-seed].
- R5: the new ARM-carried check also checked the class, so it fired before ARM-entrypoint.

I changed the test only. G-HOP2 now reports any non-validator exception under the case's own id,
and ARM-carried no longer checks the class. Then I re-ran this one suite. The other six suites
were not re-run: the test file was the only change and none of them reads it.

The other suites whose files changed (`window_optimizer.py`, `window_optimizer_integration_final.py`,
`utils/step1_sampler.py`, and through it the study body's label wall) ran side by side, each in its own
`git clone --shared` at f66b534 with the changed files copied in and checked with cmp:

| Suite | Result | Log sha256 prefix |
|---|---|---|
| test_step1_screen | MUTANTS 15/15, SENTINEL PASS | 3dff47d813803a23 |
| test_window_anchor_brief2 | MUTANTS 12/12, SENTINEL PASS | 735192bb39a5a71a |
| test_s172_d6_2_checkpoint_reconciliation | RESULT: PASS | 732924d0ab71eaf8 |
| test_step0_switches_item6c | 16/16, SENTINEL PASS | 67057e190ad3a275 |
| test_miner_skip_switch | RESULT: PASS | ceffbcca92fa081e |
| test_step1_bayes_storage_path | SENTINEL PASS | c05adfe019a10d4f |

No new file appeared in the live `~/distributed_prng_analysis/optuna_studies/` (newest entry
dated 2026-11-19). All fix-pass logs are listed in `s90d_logs/SHA256SUMS`.

Before-commit review class, added by this pass: `utils/step1_sampler.py`, which holds
`check_sampler_label`, called in the study body before any study, and `sampler_run_record`,
called at hops 2 and 3. Also the CLI option rename at `window_optimizer.py:1910-1925`, the
hop 2 record at `:1215-1218`, and the hop 3 post-search check at
`window_optimizer_integration_final.py:3823-3825`. All are Step 1 launch-path code.

### Not fixed in this pass

- **#13** (not now, by instruction): the post-search refusal raises outside the `try` that
  records `search_raised`. Today this is moot, because random is refused with `--step1-search-id`.
- **#12** (not now, by instruction), written up as an open point:

  **Open point: arm comparisons must not read `step1_trial_history`.** Each Step 1 trial is
  written to the `step1_trial_history` table under
  `run_id = step1_<prng>_<seed_start>`. The table has no column for the sampler or the
  objective (window_optimizer_bayesian.py:316-337; database_system.py:148). A bayesian (TPE)
  arm and a random arm run at the same seed_start therefore get the same run_id. The table
  refuses a second row with the same (run_id, trial_number), and the write uses
  `INSERT OR IGNORE` (database_system.py:493), so the second arm's trial rows are dropped
  with no message. The warm start for `--n-parallel` above 1 (`get_best_step1_params`) also
  ranks every row with no sampler filter. Until that table carries a sampler label, any
  comparison of the two arms reads two other sources:
  - each arm's own Optuna study file in `optuna_studies/`, whose trials and user attributes
    are that arm's alone;
  - the results JSON and `optimal_window_config.json`, which carry the sampler record (label,
    class, module, seed) and the `step1_screen` record.

  Compare the arms by the hit rate of their pools on draws the screen did not select on.
  Adding a sampler label to the table changes the schema and the run_id. That is a separate
  item for the owner.

## Fix pass 2 (s92f, from Beta X-RANDOM-SCREEN R1: Q1 and Q3 LIVE)

Base: clone of main at `7cd4158` with the R1 candidate applied, uncommitted. The R1 candidate
as Beta read it (`/mnt/scratch/s91/beta-s90d`) was the old code for fail-on-old; its five
code and test files were byte-equal to this folder's before this pass. No commit, push,
pipeline, relay, GPU, rig, ssh or real draws.

### Prior record (Beta R1 Finding 1, carried here)

Searches added for this pass: the three records Beta named, read at the cited lines.

| Record | What it says | Label |
|---|---|---|
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:3-8,159-171,259-269` | Owner-accepted (2026-11-14) Step 1 search-record design: the search record binds the sampler and budget (`search_space` row, `trials_per_chunk`); `step1_trial_history` is kept as telemetry with no authority | ALREADY RECORDED. This pass does not touch the search record; random stays refused with `--step1-search-id` |
| `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:199-215` | The screen expects named resume (`--resume-study --study-name <same>`) and tags the study at its first trial | ALREADY RECORDED. The identity added here is a separate study attribute and does not change the screen tag |
| `docs/SAMPLER_BEARING_v1.md:355-368` (section 5.1) | "Optuna does not persist the sampler in storage"; a `bayesian` resume of a `random` study would continue under TPE; "It would need the sampler recorded in the study's `user_attrs` and checked on resume" | ALREADY RECORDED as an obligation; **Q1 below implements it** |
| Beta R1 Q1, Q3 | The two LIVE objections | ALREADY RECORDED (`docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md`) |
| The n_parallel > 1 resume pick (below) | Same hazard on the second resume route; not named by Beta | NEW |

Not searched: the host outside this folder, ser8 archives, the private repository, project files
outside the repository, `logs/e2e_session/`.

### Q1: a default TPE resume could append to a random study

What changed:
- `utils/step1_sampler.py:182-235`: `STUDY_IDENTITY_ATTR = "step1_sampler_identity"`;
  `study_identity_for` (identity = label, sampler class, seed; `None` for the default label and
  for labels the module does not know); `record_study_identity`; `resume_identity_conflict`
  (a study with an identity resumes only under the same label, class and seed; a study with
  none resumes under the default label exactly as before; a known non-default label may not
  adopt it).
- `window_optimizer_bayesian.py:856-863`: a fresh study under the random control records its
  identity right after `create_study`, before the warm-start enqueue and the first trial. The
  default label writes nothing.
- `window_optimizer_bayesian.py:740-807`: in the resume loop, after `load_study`: a named
  study carrying another identity raises `Step1SamplerError` before any trial (re-raised past
  the loop's generic `except`); automatic selection skips it with a printed line.
- `utils/step1_sampler.py:255-282` and `window_optimizer_integration_final.py:3186-3210`: the
  n_parallel > 1 route (TPE workers) picks its study through `default_resume_pick`: a named
  study with an identity is refused, automatic selection takes the newest study without one. A
  study that cannot be loaded counts as having none, so that route behaves as before. Reads only.

Gates: **G-RESUME-ID** (real `BayesianOptimization` default entrypoint and study body, synthetic
draws, the screen suite's stub sieve, studies and cwd in a scratch folder): identity present at
the first trial; named default resume refused, zero sieve calls, trial count unchanged; legacy
TPE study resumes by name; automatic selection, with the random study made the newest file,
skips it and resumes the legacy study; no identity in the default study. **G-RESUME-ID-NP**: the
pick refuses and skips on stored studies, and both route branches call it. **G-DEFAULT-RESUME**:
default TPE fresh, named resume and automatic resume under pristine `f66b534` code and live code
give the same trials, study and trial attributes, sampler record and run-folder files.

Fail on old (R1 candidate, same test file): G-RESUME-ID `FAIL [RID-fresh-identity] {}`. With
that check removed in a scratch copy only: `FAIL [RID-named-refused] default TPE resumed
window_opt_…` and, with the named case also removed, `FAIL [RID-auto-skips] random study grew
3->4`. These are Beta's two reproductions. G-RESUME-ID-NP fails on old with ImportError (the pick
did not exist). G-DEFAULT-RESUME passes on old, as a parity gate should.

Mutants (applied, executed, detected under the credited id): Q1a identity not recorded
[RID-fresh-identity]; Q1b named refusal off [RID-named-refused]; Q1c auto skip off
[RID-auto-skips]; Q1d legacy study refused [RID-legacy-resume]; Q1e default label records an
identity [RID-default-writes-nothing]; Q1f default study gets an extra attribute
[G-DEFAULT-RESUME DRES-identical]; Q1g, Q1h, Q1i the n_parallel pick's named refusal, auto skip
and wiring [RNP-named-refused, RNP-auto-skips, RNP-wired].

### Q3: optimal_window_config.json said complete with no sampler record before the final check

What changed:
- `window_optimizer_bayesian.py:179,219-222,313-314`: `create_incremental_save_callback` takes
  `sampler_record`; when given, both provisional writes (best so far, and "no successful trials
  yet") carry it as `step1_sampler`. The study body passes it only under the random control
  (`:928-930`): `dict(sampler_metadata)`, which `check_sampler_label` verified at entry.
- `window_optimizer_bayesian.py:948-957`: under the random control the study body no longer
  marks the file complete; it stays `in_progress`. The default call is unchanged.
- `window_optimizer_bayesian.py:352-368`: `finalize_incremental_output(...,
  expected_sampler_record=None)`; with a record it marks complete only if the file carries
  exactly that record (`utils/step1_sampler.py:238-252`), else `Step1SamplerError` and the file
  is left as it was.
- `window_optimizer_integration_final.py:3835-3840` (hop 3): after `sampler_run_record` passes,
  the file is finalized with that record. Hop 2 then writes the final config at `--output` as
  before, carrying the record.
- Test only: `_ow_capture` now runs in a scratch folder (`tests/test_step1_random_screen.py:
  870-885`), because hop 3 now finalizes the relative `optimal_window_config.json` under random.

Gate: **G-Q3-WRITES**. (1) Real hop 3 over the real study body, stub sieve: all 4 provisional
writes carry the verified record and none says complete; after the check the file says complete
with the record. (2) A failure after the study (the returned record is given seed 12): hop 3
refuses, the save is not reached, and the file stays `in_progress` with the study's seed-11
record. (3) The finalizer refuses a file with no record or another record. (4)
`run_bayesian_optimization` (hop 2) with `--output` elsewhere, through the real hop 3 and study
body to its final write. The coordinator class and the coverage DB writer are stubbed; the TRSE
path does not exist. The alternate file carries the record; the standard-path file says complete
with the same record. In every case, no `.json` in the run folder says complete without the record.
Default files: G-DEFAULT-RESUME compares `optimal_window_config.json` byte for byte with
`f66b534`'s code after fresh, named-resume and automatic-resume runs, with the two wall-clock
values (`last_updated`, `completed_at`) masked.

Fail on old: G-Q3-WRITES `FAIL [W-provisional-record] write 0: {"status": "in_progress", …}`
(no record). Sections (2) and (4) run alone in scratch copies: `FAIL
[W-not-complete-before-check] status complete after a failed check` and `FAIL
[W-provisional-record] standard path: {"status": "complete", …}` (no record). These are Beta's
two reproductions.

Mutants: Q3a provisional writes without the record [W-provisional-record]; Q3b study body
finalizes under random [W-not-complete-before-check]; Q3c hop 3 finalize removed
[W-complete-after-check]; Q3d finalizer's record check off [W-finalize-refuses]; Q3e default
callback adds a key [G-DEFAULT-RESUME DRES-files-identical]. A1 (fix pass 1) was re-anchored
to the changed hop 3 line (`_s1s_rec = …`) and still credits G-OW-RANDOM [OW-post-check].

In the dev run, Q3a was caught by the hop 3 finalize guard (credited `W-ran`), not by the
provisional-write check. I moved the provisional-write check ahead of the run-outcome check
(test only) and re-ran that mutant alone: DETECTED under [W-provisional-record]. The final
proof below is a single run.

### Q6

The new gates sit in the same suite as the parity gates. Final run: G-DEFAULT-OBJ, G-DEFAULT-CLI
and G-DEFAULT-OW PASS.

### Final proof (one run each, side by side, each in its own `git clone --shared` of this folder with the five changed files copied in and checked with `sha256sum -c`; logs `/mnt/scratch/s92/proof/*.log`)

| Suite | Result | Log sha256 prefix |
|---|---|---|
| test_step1_random_screen | GATES 19/19, MUTANTS 40/40 DETECTED, SENTINEL PASS | c474e2e61691c510 |
| test_step1_screen | GATES 16/16, MUTANTS 15/15, SENTINEL PASS | 969825cd4dc165ee |
| test_window_anchor_brief2 | GATES 18/18, MUTANTS 12/12, SENTINEL PASS | 8bf5f4c123c3550e |
| test_s172_d6_2_checkpoint_reconciliation (empty `optuna_studies/`) | 31/31, 25 mutants killed, RESULT: PASS | 997ebb89d10b4243 |
| test_step0_switches_item6c | 16/16, SENTINEL PASS | 7054a77b8beb1b92 |
| test_miner_skip_switch | 32/32 gates, 48/48 mutants, RESULT: PASS | dd1e1794ca4303d6 |
| test_step1_bayes_storage_path | SENTINEL PASS | 3b279347140d2bc0 |

No file was left in any proof clone beyond the copied-in changes.

### Not fixed in this pass

- Attack #12 and #13, the warm-start pin, and the `sampler_module`/`optuna_version` check: not
  now, by instruction (status unchanged from fix pass 1 and Beta R1 Q3, Q5).
- A random study's identity is written at creation, so a random study made before this pass
  carries none. A default resume would treat it as legacy TPE. Any such study exists only from
  development runs, because the random screen has not landed.
- Nothing here measures pool hit rate against `k/1000`. No claim is made about it.

### Landing file list (sha256)

| File | sha256 |
|---|---|
| `window_optimizer.py` (R1 candidate; unchanged in this pass) | b86cdfcc069ecaf1429fe873ee0d46c3a25da7f260bf92b7bd5897873a214686 |
| `window_optimizer_bayesian.py` | f8ca4e0da3da70445c2b7f8123a885e0b389646a28584321653716c43ab6af1d |
| `window_optimizer_integration_final.py` | db2cf2cbbc330b468b711d872ad1d90edaf621d8a783df532214834f0989cd02 |
| `utils/step1_sampler.py` | 5e3e9c68653cb6da50f42d24196b0a5f0a3e352f7550585a4a87fd70c24c4c69 |
| `tests/test_step1_random_screen.py` | 3061f48d014fa3bee9684f13f9a0bcd749bd44d32fb66a610e3a8135198da08a |
| `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md` | this file |
| `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md` | unchanged |

Before-commit review class added by this pass: the study body's resume loop and fresh-study
identity write, the incremental-save callback and finalizer (`window_optimizer_bayesian.py`), the
hop 3 finalize and the n_parallel > 1 study pick (`window_optimizer_integration_final.py`). All
are Step 1 launch-path code. No attack agent has read this pass yet; one should run before the
R2 request.

## Fix pass 3 (s92g, from attack s92x)

Base: this folder (clone of main at `7cd4158`, R1 candidate and fix pass 2 applied, uncommitted).
The fix pass 2 files at the sha256s listed above, as held in `/mnt/scratch/s92/proof/
test_step1_random_screen`, served as the old code for the fail-on-old runs. No commit, push,
pipeline, relay, GPU, rig, ssh or real draws. Every run used synthetic draws and the screen
suite's stub sieve, in scratch folders.

### Prior record

No new search. This pass acts only on `docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md`,
whose Prior record section labels #1 to #9 NEW and finds nothing that CHANGES A RULING. The lead
decisions for #2 and #9 come from the task brief (`/home/michael/tfm_worktrees/_briefs/s92g.txt`).
#2 follows the CLI's existing refusal of `--resume-study` with the random control
(`utils/step1_sampler.step1_sampler_refusals`). Not searched: as in fix pass 2.

### Per finding

**#1 (BREAK): the n_parallel pick created a store file.** `utils/step1_sampler.py:259-280`
(`study_identity_at`): a sqlite URL whose file does not exist now returns None without opening it.
An existing store is opened through `RDBStorage(..., skip_table_creation=True)`. A missing named
study therefore passes through `default_resume_pick` (`:283-302`) with no file created. The route's
next line, `if not os.path.exists(...)`, creates the study as f66b534 did. Gate: **G-RESUME-ID-NP**
`[RNP-writes-nothing]` compares every file in the store folder (name, sha256, mtime) before and after
all the picks and after the route's resume branches. It also checks that no `window_opt_0.db`
exists. `[RNP-route-missing]` runs the route's own pick and create lines
(`window_optimizer_integration_final.py`, "Determine shared Optuna study name" to "Divide trials",
with the one production store base mapped to the scratch folder) for a named study that does not
exist. The workers' step (`load_study` by name) is then run. The study is created and loads with
0 complete trials, the same as under f66b534's lines on the same input. Fail on old:
`FAIL G-RESUME-ID-NP [RNP-writes-nothing] ... changed ['window_opt_0.db']`. With that check
removed, in a scratch copy only: `FAIL [RNP-route-missing] live route, missing named study:
window_opt_1 worker load: KeyError: 'Record does not exist.'` (the attack's reproduction). The
stray files the old gate left (three `window_opt_0.db` under `/mnt/scratch/s92/dev1/data/`, plus
two from this pass's own fail-on-old and mutant runs) were removed. None exists under
`/mnt/scratch/s92` or `/tmp`. Mutant G1 (the missing-file guard off): DETECTED `[RNP-writes-nothing]`.

**#2: a random study is never resumed (lead decision).** `utils/step1_sampler.py:189-192`
(`RANDOM_STUDY_NEVER_RESUMED`) and `:214-233` (`resume_identity_conflict`): a study carrying an
identity conflicts with every request, the same label, class and seed included. A study with no
identity is unchanged (default resumes it; random may not adopt it). Both routes give the reason
"a study made by a random screen is never resumed, by any sampler or seed; a random screen starts
a new study" (`window_optimizer_bayesian.py:767-776`; `utils/step1_sampler.py:291-295`).
Automatic selection skips such a study on both routes (`window_optimizer_bayesian.py:777-779`,
`utils/step1_sampler.py:296-301`). Gate: **G-RESUME-ID** `[RID-same-seed-refused]`: a named resume
under random seed 11 of the seed-11 study is refused before any trial, with zero sieve calls, both
studies' trial counts unchanged, and that reason in the message. An automatic random resume goes to
a fresh study. Fail on old: `FAIL G-RESUME-ID [RID-same-seed-refused] resumed window_opt_…`.
Mutant G2 (the fix pass 2 rule: an exact identity resumes): DETECTED.

**#9: complete only after hop 2's final write (lead decision).** `window_optimizer_integration_final.py:3836-3839`:
hop 3 still runs `sampler_run_record`, but no longer finalizes, so `optimal_window_config.json`
stays `in_progress` with its record. `window_optimizer.py:1348-1356`: `run_bayesian_optimization`
(hop 2), under random only and right after the final config is written at `--output`, calls
`finalize_incremental_output(..., expected_sampler_record=optimal_config['step1_sampler'])`. When
`--output` is the standard path (the CLI default), the final write already carries the record and
`status complete` through the existing merge, and the finalizer re-checks it. Docstring and print
text: `window_optimizer_bayesian.py:356-360, 954-959`. **A direct `optimize_window` call with no hop 2
leaves the file `in_progress`.** No certified gate broke and no default file changed: the default
path never reaches the new line, and G-DEFAULT-RESUME, G-DEFAULT-OBJ and G-DEFAULT-OW pass. Gate:
**G-Q3-WRITES**. `[W-hop3-in-progress]`: after hop 3 reaches the save, and after an injected failure
on the line after hop 3's record check, the file is `in_progress` with the record.
`[W-not-complete-before-final]`: a failure at hop 2 before the final write
(`inject_agent_metadata` raises), for both the default `--output` and an alternate one, leaves the
standard file `in_progress` with the seed-11 record. `[W-complete-after-check]`: complete after the
final write, for the alternate `--output` and the default one. Fail on old: `FAIL G-Q3-WRITES
[W-hop3-in-progress] {"status": "complete", …}`. Mutant M9 (hop 3 finalize put back): DETECTED.

**#4 to #8: gates only.** Each attack mutant was rewritten against this pass's code where its
anchor had changed. Each was applied, executed (marker) and detected under the credited id, in
the final run:

| Mutant | What it does | Credited |
|---|---|---|
| M13 | identity recorded only when there is no `trial_history_context` | G-RESUME-ID [RID-fresh-identity]; the random study is now made with a context |
| M1 | a study with the same strategy resumes (strategy compared only) | G-RESUME-ID [RID-same-seed-refused] |
| M1c | a study with another seed resumes | G-RESUME-ID [RID-other-seed-refused] |
| M2 | random adopts a no-identity (legacy) study | G-RESUME-ID [RID-random-over-legacy] |
| M3 | the route's automatic branch ignores the pick | G-RESUME-ID-NP [RNP-route-auto] |
| M4 | the route's pick reads a wrong store base | G-RESUME-ID-NP [RNP-route-named] |
| M11 | the route's named branch never calls the pick | G-RESUME-ID-NP [RNP-route-named] |
| Q1i | the same, as written in fix pass 2 (re-credited from the removed text check RNP-wired; it now executes its hit) | G-RESUME-ID-NP [RNP-route-named] |
| M10 | the pick returns the oldest study (candidates reversed) | G-RESUME-ID-NP [RNP-newest]: two legacy studies, the newest is picked, as at f66b534 |
| M5 | the finalizer compares the seed only | G-Q3-WRITES [W-finalize-refuses]: the right seed with another label, and with another class, are refused |
| M6 | hop 2 finalizes against the file's own record | G-Q3-WRITES [W-final-refuses]: hop 2, given a standard file whose record was removed or set to seed 12 after hop 3, raises and leaves it not complete |
| M8 | the "no successful trials yet" write drops the record | G-Q3-WRITES [W-provisional-record]: trial 0 pruned, so the first provisional write comes before any completed trial |
| M7 | a default study with `sampler_seed None` gets an extra user attribute | G-DEFAULT-RESUME [DRES-unseeded-identical]: the real default entrypoint (`BayesianOptimization` over unseeded TPE), fresh and named resume, under f66b534 and live code: study and trial attributes, sampler record, strategy, trial count and file names and keys identical (trial parameters come from an unseeded RNG and are not compared; the seeded runs compare them) |

RNP-wired (a text search) is replaced by the executed route lines. Its `hit()` call, which marked
execution without executing anything, is removed. Q3c is re-anchored to the hop 2 finalize line
(`window_optimizer.py`) and credits [W-complete-after-check]. Q3b now first fails
[W-hop3-in-progress] (see Final proof).

### Final proof (side by side, each suite in its own `git clone --shared` of this folder with the five changed files copied in and checked with `sha256sum -c`; logs `/mnt/scratch/s92/proof3/*.log`)

| Suite | Result | Log sha256 prefix |
|---|---|---|
| test_step1_random_screen | GATES 19/19, MUTANTS 55/55 DETECTED, SENTINEL PASS | 4e2f6ce1f965562d |
| test_step1_screen | GATES 16/16, MUTANTS 15/15, SENTINEL PASS | ca36534aed29fb05 |
| test_window_anchor_brief2 | GATES 18/18, MUTANTS 12/12, SENTINEL PASS | 61b5314e61497f86 |
| test_s172_d6_2_checkpoint_reconciliation (empty `optuna_studies/`) | 31/31, 25 mutants killed, RESULT: PASS | d81c5815685648b6 |
| test_step0_switches_item6c | 16/16, SENTINEL PASS | b64ae309a268e3e8 |
| test_miner_skip_switch | 32/32 gates, 48/48 mutants, RESULT: PASS | 19a0e1a76ac343c5 |
| test_step1_bayes_storage_path | SENTINEL PASS | 7d74bcc221996ece |

**test_step1_random_screen ran twice; this is a deviation from "no repeat runs".** Run 1
(`test_step1_random_screen.run1.log`, sha256 prefix 2b03712ae35f3eee) had GATES 19/19 and MUTANTS
54/55. The miss was Q3b (the study body finalizes under random). It was applied, executed and
caught, but under the new check [W-hop3-in-progress], which runs before its credited id
[W-not-complete-before-check], so the harness scored it SURVIVED. I re-credited Q3b to
[W-hop3-in-progress] (one line, test file only; the four code files are unchanged) and ran that one
suite once more in a fresh clone: the result above. The six other suites read no line of the test
file and were not re-run. No file was left in any proof clone beyond the copied-in changes. This
folder has no `data/` or `optuna_studies/` left.

Dev runs before the proof: the five touched gates alone (all PASS), the 17 new or re-anchored
mutants alone (17/17 DETECTED), and fail-on-old as quoted above. G-DEFAULT-RESUME passes on old, as
a parity gate should.

### Not fixed in this pass (open points)

- **#3:** the n_parallel pick takes a study it cannot load. A random study whose store is locked
  by a live writer counts as having no identity, and automatic selection can then pick it for TPE
  workers. The base route did the same: it picked by mtime and never read identity. Likelihood is
  low: it needs a random run writing in the same tree while a default n_parallel > 1 run
  auto-resumes, and the operator runs one Step 1 at a time. Not now, by instruction.
- **The interrupt case** (SIGINT during a random study, then hop 3 or hop 2) was not run. By
  reading only: the file would stay `in_progress` with its record, because only hop 2 marks it
  complete.
- **The full n_parallel > 1 route with real partition workers** was not run. The gate executes
  the route's pick and create lines and the workers' `load_study` step, not the dispatcher or the
  workers.
- **A direct `optimize_window` call (no hop 2)** leaves `optimal_window_config.json` `in_progress`
  under random, by the #9 decision.
- Carried from earlier passes, unchanged: attack s90dx #12 and #13, the warm-start pin, the
  `sampler_module`/`optuna_version` check, and random studies made before fix pass 2 (no identity;
  development only).
- Nothing here measures pool hit rate against `k/1000`. No claim is made about it.

### Landing file list (sha256)

| File | sha256 |
|---|---|
| `window_optimizer.py` | 935576961b4b49a88b1e7b7431154cffdfafdfe1c4b8b8d8ccdc64da8f93ffce |
| `window_optimizer_bayesian.py` | 6d2b80d74996dc13ed3691fd48d4a85b43d60a44d7d2d4a2b3b407a950351b66 |
| `window_optimizer_integration_final.py` | c7513ded299b931788463bedcfb597f1afeef2f86e44349d1c4ed7bb6f627d63 |
| `utils/step1_sampler.py` | 6f0a5eebf05bbe8cb3bd827479f1e06170b2e77b2ffacea7f593a7f3ea7c30bb |
| `tests/test_step1_random_screen.py` | 81c5fee6314d4d4e45b99eb9b73e5f313829289d0140c39d622f58b76a0108a6 |
| `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md` | this file |
| `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md` | unchanged |
| `docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md` | unchanged (attack s92x's report) |

Before-commit review class touched by this pass: `study_identity_at`, used by the n_parallel > 1
study pick (Step 1 launch path); the resume identity rule; the hop 2 finalize
(`window_optimizer.py`). No attack agent has read this pass.

## Fix pass 4 (s92h, from attack s92x #3; owner 2026-12-04 06:50: "Go ahead and fix this as well")

Base: this folder after fix pass 3 (uncommitted, base `7cd4158`). No commit, push, pipeline, relay,
GPU, rig, ssh or real draws. Every run used synthetic draws and the screen suite's stub sieve, in
scratch folders.

### Prior record

No new search. This pass acts only on attack s92x finding #3
(`docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md`, labelled NEW in its Prior record) and on
the lead decision in the task brief (`/home/michael/tfm_worktrees/_briefs/`, s92h task text), which
follows the owner's go-ahead quoted above. Fix pass 3 recorded #3 as an open point. Not searched:
as in fix pass 2.

### What changed

- `utils/step1_sampler.py:262-300` (new `read_study_identity`, replacing `study_identity_at`):
  a store read now gives one of three answers. `absent` = no store file; it is not opened, so
  it is not created (fix pass 3 #1, kept). `read` = the study loaded; its identity, or None for a
  legacy or default TPE study. `unreadable` = the store exists but the study could not be loaded
  (locked by a live writer, damaged, or no study of that name), with the driver's own error as the
  reason (for example `OperationalError: database is locked`).
- `utils/step1_sampler.py:268-273` (`_read_only_url`): an existing sqlite store is opened
  through a SQLite URI with `mode=ro`, table creation still skipped. The read can neither write
  nor take a write lock. The lock wait is the sqlite driver's default, 5.0 s, the same as before
  (measured: 5.0 s under the lock, before and after).
- `utils/step1_sampler.py:308-343` (`default_resume_pick`). If the requested (named) study's store
  exists but cannot be read, the study is refused before any worker starts (`:322-327`). The
  message names the store path and the reason, and says the study's identity is unknown, so it is
  not treated as a legacy study and nothing was written. Automatic selection skips an unreadable
  store and prints one line naming the store and the reason (`:336-339`), then takes the newest
  study whose identity was read and is absent. A named study whose store does not exist still
  passes through, and the route creates it as at f66b534.
- `window_optimizer_integration_final.py:3186-3192`: comment only. The route's lines are unchanged.

**The default run is unchanged when every store loads.** When every store loads, the pick returns
the same study as in fix pass 3 and writes nothing. The pick is the only place a store is read
read-only. The default-path gates G-DEFAULT-RESUME, G-DEFAULT-OBJ and G-DEFAULT-OW all pass, and
so do G-RESUME-ID-NP `[RNP-newest]`, `[RNP-route-*]` and `[RNP-writes-nothing]`. The only cases
that behave differently are stores that do not load. At f66b534 the route never read a store: it
handed such a study to the workers, and their `load_study` then failed on a damaged or name-less
store. On a locked store it waited for the lock.

**Single-process route compared with the n_parallel route** (`window_optimizer_bayesian.py:752-811`,
not changed):
- Automatic selection: both routes skip an unreadable store. The single-process route prints
  `Could not load <name> (...)`.
- **Named study that exists but cannot be read: the routes differ.** The single-process route prints
  `Could not load`, then `No resumable study found — starting fresh`, and starts a NEW study under a
  new name. When a checkpoint resume is in force, the S172 D6.2 wall refuses instead. The n_parallel
  route refuses. In both routes no trial is appended to the unreadable study. The single-process
  behaviour is f66b534's and was left alone. Making it refuse too is a change to the base route and
  is the lead's call.
  **Corrected in fix pass 5 (Beta R2 Finding 2):** this bullet describes the selectors' own blocks.
  Driven through `optimize_window`, a named study whose store exists but cannot be read never reaches
  either selector: the earlier preflight (`_step1_skip_delivery_preflight`) stops it with SQLite's own
  error on both routes, exactly as at f66b534. See "Fix pass 5", G-NAMED-PREFLIGHT.
- Already different before this pass, and not changed: a named study whose store is missing (the
  single-process route starts fresh under a new name, the n_parallel route creates the named
  study). The single-process route also skips studies with 0 trials, finished studies and
  switched-on studies, which the n_parallel route does not.
- The single-process route opens the store read-write with Optuna's defaults. It waits the same
  5 s on a lock.

### Gate: G-RESUME-LOCK-NP (new; `tests/test_step1_random_screen.py:1375-1490`)

Fixture: three stores, newest first:
- a zero-byte damaged store;
- a random study (seed 5, identity recorded) held under `BEGIN EXCLUSIVE` by a live sqlite holder;
- a legacy TPE study.

Checks:
- `[RNP-lock-auto]`. Automatic selection returns the legacy study twice: once directly and once
  through the route's own executed lines, where the workers' `load_study` loads it with 1 trial.
  The pick prints exactly one line for the locked store, with its path, "could not be read" and
  "locked".
- `[RNP-lock-named]`. The named locked study is refused, both by the pick and by the route's
  lines. The message has the path and "not treated as a legacy".
- `[RNP-lock-writes-nothing]`. Every file in the store folder (name, sha256, mtime) is unchanged.
- `[RNP-lock-wait]`. Each locked pick takes under 8 s (measured 5.0 s).
- `[RNP-lock-holder]`:
  - the holder takes its lock after the unlocked reads;
  - after all the picks it is still in its transaction and still holds the lock exclusively (a
    probe connection is refused);
  - afterwards every store can be locked exclusively, so no read left a lock behind.

One mutant per case, each applied, executed (marker) and detected under its credited id in the
final run:

| Mutant | What it does | Credited |
|---|---|---|
| H1 | automatic selection treats an unreadable store as legacy (the attack's behaviour) | [RNP-lock-auto] |
| H2 | a named unreadable store passes as legacy | [RNP-lock-named] |
| H3 | the store is opened read-write with table creation on (schema written into the damaged store) | [RNP-lock-writes-nothing] |
| H4 | a read leaves an open read transaction (a SHARED lock) behind | [RNP-lock-holder] |
| H5 | the lock wait is raised to 12 s | [RNP-lock-wait] |

Re-anchored in G-RESUME-ID-NP:
- G1 turns off the missing-file check. With the read-only open, a missing store is no longer
  created but becomes unreadable, so the named missing study is refused. G1 is re-credited to
  `[RNP-legacy]`, which now catches a refusal as a failed check instead of an unexpected error.
- Q1h is re-anchored to the new `if have is None` line.

**The attack's reproduction** was rebuilt from the attack's appendix, because the original
`/tmp/s92x/scripts/` is gone. Script and output: `/mnt/scratch/s92/proof4/x_lock.py` and
`x_lock.out`. The output:
- unlocked pick: `window_opt_100` (the random study skipped as a random screen study);
- **locked pick: `window_opt_100` (5.0s)**, with
  `store …/window_opt_200.db could not be read (OperationalError: database is locked) -- skipping`;
  under fix pass 3 the attack got `window_opt_200`;
- locked named: REFUSED (5.0 s);
- the holder then committed its own write.

### Final proof (side by side, each suite in its own `git clone --shared` of this folder with the five changed files copied in and checked with `sha256sum -c`; logs `/mnt/scratch/s92/proof4/*.log`, all rc=0)

| Suite | Result | Log sha256 prefix |
|---|---|---|
| test_step1_random_screen | GATES 20/20, MUTANTS 60/60 DETECTED, SENTINEL PASS | a3e179b06f8d7498 |
| test_step1_screen | GATES 16/16, MUTANTS 15/15, SENTINEL PASS | 18a32e8e9984f47f |
| test_window_anchor_brief2 | GATES 18/18, MUTANTS 12/12, SENTINEL PASS | 353338b27c0761dc |
| test_s172_d6_2_checkpoint_reconciliation (empty `optuna_studies/`) | 31/31, 25 mutants killed, RESULT: PASS | 88ea6517063c0600 |
| test_step0_switches_item6c | 16/16, SENTINEL PASS | 46b10a612ed613d4 |
| test_miner_skip_switch | RESULT: PASS | 12457ef79e59bbdc |
| test_step1_bayes_storage_path | SENTINEL PASS | afa4ddc73a5949a4 |

Each suite ran once. The six other suites ran because `window_optimizer_integration_final.py`
(comment only) and `utils/step1_sampler.py` changed.

Dev runs before the proof:
- G-RESUME-LOCK-NP alone, twice: before and after the reason text was shortened to the driver's
  error;
- G-RESUME-ID-NP alone;
- the seven new or re-anchored mutants alone (7/7 DETECTED).

No proof clone holds anything beyond the copied-in files, and this folder has no `data/` or
`optuna_studies/`.

### Still open

- **Named study that cannot be read on the single-process route:** that route still starts fresh
  under a new name, where the n_parallel route refuses (see above). Lead's call.
  (Corrected in fix pass 5: through `optimize_window` neither route gets that far; the earlier
  preflight raises first, as at f66b534.)
- **A hot journal left by a crashed writer:** the read-only open cannot roll it back, so that store
  reads as unreadable (skipped or refused) until a writer opens it. Reasoned from SQLite's
  read-only rules, not run.
- **A reader still holds SHARED locks while it reads**, as any reader does (milliseconds at these
  store sizes). It takes no write lock and keeps nothing open after the read (`[RNP-lock-holder]`).
- Carried from fix pass 3, unchanged:
  - the interrupt case;
  - the full n_parallel > 1 route with real partition workers;
  - a direct `optimize_window` call leaves the file `in_progress`;
  - attack s90dx #12 and #13, the warm-start pin, the `sampler_module`/`optuna_version` check, and
    random studies made before fix pass 2.
- No attack agent has read this pass. Before-commit review class touched: the n_parallel > 1 study
  pick (Step 1 launch path).
- Nothing here measures pool hit rate against `k/1000`. No claim is made about it.

### Landing file list (sha256)

| File | sha256 |
|---|---|
| `window_optimizer.py` | 935576961b4b49a88b1e7b7431154cffdfafdfe1c4b8b8d8ccdc64da8f93ffce (unchanged since fix pass 3) |
| `window_optimizer_bayesian.py` | 6d2b80d74996dc13ed3691fd48d4a85b43d60a44d7d2d4a2b3b407a950351b66 (unchanged since fix pass 3) |
| `window_optimizer_integration_final.py` | 4c5b4b12f4c514dbb19b1ff3ad085109b044bd1a33da03d5b1a27fee44f683f2 |
| `utils/step1_sampler.py` | c6b107be157cdfabc96ffc39f7433a236a49271f13dedfa759dc790c789d3647 |
| `tests/test_step1_random_screen.py` | ba2065b8f5e6e666117fb884dbeb687c4e05abcce38e4f4234b8fc4903a61e82 |
| `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md` | this file |
| `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md` | unchanged |
| `docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md` | unchanged |

## Fix pass 5 (s92i, from Beta X-RANDOM-SCREEN R2, final round; owner: no round 3)

### Prior record

Searches as in fix passes 2-4 (carried). Source read: `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md`
(whole file). Labels: Finding 1 and Q1 are **NEW** in R2 (Beta's own label) and fixed here under
the lead's decisions in brief s92i. Finding 2 is an evidence limit on fix pass 4's report and is
**ALREADY RECORDED** base behaviour at f66b534; no code changes for it. **CHANGES A RULING:** none.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

### What changed

- **Finding 1 (LIVE): the second standard-path write.**
  - `window_optimizer.py:1354-1362`. Under the random control, when `--output` resolves
    (`os.path.realpath`) to `optimal_window_config.json`, the finalize call is skipped. The base's
    final write just above (`window_optimizer.py:1347-1348`) has already published the complete
    config with its record. Its status is `complete` from the existing merge at :1221-1236. So the
    config is published once, and the file is never reopened in truncate mode.
  - `window_optimizer_bayesian.py:374-407`. With an alternate `--output`, `finalize_incremental_output(...,
    expected_sampler_record=...)` now marks the provisional standard-path file complete through
    `_s1s_atomic_json`. That writes a temp file in the same folder, fsyncs it, keeps the old file's
    permission bits and calls `os.replace`. On any failure it removes the temp file and re-raises, so
    the earlier valid `in_progress` file stays as it was. The default branch
    (`expected_sampler_record is None`) is byte-for-byte the old truncate write.
- **Q1 (THEORETICAL): the same-second fallback name.**
  - `window_optimizer_integration_final.py:3218-3227`, in the n_parallel > 1 route's automatic
    fallback. If `window_opt_<int(time)>` is already the name of a store in `optuna_studies/`, the route
    uses `_1`, `_2`, and so on until it reaches a name with no store. It never reuses a name. With no
    clash, the name is the one f66b534 gives, and so is the route's own existence check before
    `create_study`.
- **Finding 2 (evidence limit): no behaviour change. Report corrected** (inline notes in fix pass 4's
  route comparison and Still open).
  - The new selectors never see a named study whose store exists but cannot be read.
    `optimize_window` stops it in the earlier preflight, `_step1_skip_delivery_preflight`
    (`window_optimizer_integration_final.py:1811-1814`, `load_study`), with SQLite's own error. This
    happens on both routes, exactly as at f66b534, and no search and no worker starts.
  - Locked store: `OperationalError: database is locked`, and the store is unchanged.
  - Zero-byte store: it **grows from 0 to 114,688 bytes** in that preflight, then raises
    `KeyError: 'Record does not exist.'`. f66b534 does the same, so this is **base behaviour, not
    fixed**.
  - The read-only guarantee and the "could not be read" message from fix pass 4 are therefore proven
    for the selector's own block (`utils/step1_sampler.default_resume_pick`, G-RESUME-LOCK-NP) only.
    The single-process "start fresh under a new name" described in fix pass 4 is what the inner
    study loop does when called directly. It is not what a full `optimize_window` run does.

### Gates (`tests/test_step1_random_screen.py`)

- **G-CFG-ONCE** (`:1954-2048`). Runs hop 2 to its end through the real hop 3 and the real study
  body. A partial write followed by `OSError`, and a bare `OSError`, are each injected at the
  finalize's write, for the default and for an alternate `--output`.
  - Default `--output`: no second write happens. The file is valid JSON, complete, with the record
    and the agent metadata.
  - Alternate `--output`: the injected failure is raised. The standard-path file is still valid JSON,
    `in_progress`, with its record. No temp file is left. Nothing says complete without the record.
  - Plus a unit check: the atomic finalize keeps mode 0640.
  - **On the fix pass 4 code, rebuilt and checked against its landing sha256, it FAILS:**
    `[CFG-once-std] std/partial: 1 second write(s); OSError ... s92i injected`.
- **G-FALLBACK-NAME** (`:2051-2095`). Runs the route's own lines with a fixed clock equal to a random
  study's creation second, with `<name>_1` also taken.
  - The route creates the new study `<name>_2`, which has 0 trials. A worker trial goes to it.
  - The tagged store's bytes, mtime and trial count are unchanged.
  - With no clash, live and f66b534 give exactly `window_opt_1700000000` and the same files, for the
    fallback and for the fresh branch.
  - **On the fix pass 4 code it FAILS:** `[FBN-fresh-name] ... the route took window_opt_1796399432`.
- **G-NAMED-PREFLIGHT** (`:2098-2218`). Runs `optimize_window` with the default sampler and a named
  resume, n_parallel 1 and 2, on a store under an EXCLUSIVE lock and on a zero-byte store. The live
  code and the f66b534 files run in subprocesses side by side, with worker processes stubbed to
  refuse.
  - Live and base raise the same exception with the same message in the same function
    (`_step1_skip_delivery_preflight`).
  - The selector is called 0 times, no search is dispatched and no worker starts.
  - The size changes match base (zero-byte: 0 to 114,688; locked: unchanged).
  - The holder keeps its lock.
  - This gate records base behaviour. It passes on the fix pass 4 code as well, by design.
- **Mutants**, each applied, executed and detected in the final run:
  - **I1**: the standard-path skip off (`CFG-once-std`).
  - **I2**: the atomic finalize replaced by the truncate write (`CFG-alt-valid`).
  - **I3**: the suffix loop off (`FBN-fresh-name`).
  - **I4**: the first preflight's load skipped (`NPF-same-as-base`: the stop moves to the budget
    preflight).
- Helper changes, both no-ops by default: `_run_route(..., clock=None)` and `_ow_capture(...,
  cwd=None)`. Also: the mutant child routes `window_optimizer_integration_final.py` mutants for
  G-NAMED-PREFLIGHT through the subprocess file copy, the same way as for G-DEFAULT-OW.

### Final proof

Setup: every suite ran once, side by side, each in its own `git clone --shared` of this folder. The
five changed files were copied in and checked with `sha256sum -c`. Logs:
`/mnt/scratch/s92/proof5/*.log`; all rc=0.

| Suite | Result | Log sha256 prefix |
|---|---|---|
| test_step1_random_screen | GATES 23/23, MUTANTS 64/64 DETECTED, SENTINEL PASS | c9b3446ce225a6f7 |
| test_step1_screen | GATES 16/16, MUTANTS 15/15, SENTINEL PASS | 2bb5911c908d31bb |
| test_window_anchor_brief2 | GATES 18/18, MUTANTS 12/12, SENTINEL PASS | 214fffa9f10f91e5 |
| test_s172_d6_2_checkpoint_reconciliation (empty `optuna_studies/`) | 31/31, 25 mutants killed, RESULT: PASS | b8752c8419532fda |
| test_step0_switches_item6c | 16/16, SENTINEL PASS | 757cd45b74042a98 |
| test_miner_skip_switch | RESULT: PASS | 6481dbe2ef714229 |
| test_step1_bayes_storage_path | SENTINEL PASS | bf2af216f3c14a44 |

The six other suites ran because the three window_optimizer files changed. Dev runs before the
proof:
- the three new gates once on the fixed code;
- the same three once on the fix pass 4 code (rebuilt in `/mnt/scratch/s92/s92i_pre`; its three files
  match fix pass 4's landing sha256).

Default-path parity gates G-DEFAULT-OBJ, G-DEFAULT-CLI, G-DEFAULT-OW and G-DEFAULT-RESUME stay
green against f66b534.

### Still open

- **The one standard-path write is the base's truncating write** (`window_optimizer.py:1347-1348`), the
  same write a default run makes at f66b534. A failure inside it still damages the file. Making it
  atomic would change a default run's write path. Lead's call.
- **Same-second clash on the fresh branch:** the n_parallel > 1 fresh branch (no `--resume-study`) can
  still take an existing store's name within the same second, as at f66b534. If that store is a random
  study, TPE workers would append to it. It was not changed, because the lead's decision covered the
  fallback only and a change here would alter a default run with a clash. Lead's call.
- **Race between two invocations:** a store created by another invocation between the existence
  check and `create_study(load_if_exists=True)` is still loaded. Not closed.
- **Hard links:** a hard-linked alternate `--output` that is the same file as the standard path is
  treated as alternate (realpath does not see hard links). The atomic replace then breaks the link.
  Reasoned, not run.
- **Named zero-byte store:** it grows to 114,688 bytes in the preflight. Base behaviour, recorded,
  not fixed.
- Carried from fix pass 4: the hot-journal case, readers' SHARED locks, the interrupt case, the full
  n_parallel route with real partition workers, a direct `optimize_window` call leaving the file
  `in_progress`, attack s90dx #12/#13, the warm-start pin, the `sampler_module`/`optuna_version` check,
  and random studies made before fix pass 2.
- No attack agent has read this pass. Before-commit review class touched: the n_parallel > 1 study
  pick (Step 1 launch path).
- Nothing here measures pool hit rate against `k/1000`. No claim is made about it.

### Landing file list (sha256)

| File | sha256 |
|---|---|
| `window_optimizer.py` | fe0f3195d2b9ad2fb03084d294a64691e3f9f645a0788a117f21964febcb2c9a |
| `window_optimizer_bayesian.py` | 9ae290696facec11b3aa049686dd4aa7ec29f43cd9d04f95184af1d20efccbef |
| `window_optimizer_integration_final.py` | b82fd7a327cad48649f4cbd03e59de22f2cc1c13bc8e6c78a2183c4b2788361d |
| `utils/step1_sampler.py` | c6b107be157cdfabc96ffc39f7433a236a49271f13dedfa759dc790c789d3647 (unchanged since fix pass 4) |
| `tests/test_step1_random_screen.py` | e9a12d25a2383b908af7ae989e2d2edf6edc4f31c5ce647b92a96fbf0e5dac21 |
| `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md` | this file |
| `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md` | unchanged |
| `docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md` | unchanged |
