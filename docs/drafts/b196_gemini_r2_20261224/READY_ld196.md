BUILT: yes
## Prior record

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `ebb6f68`. `git apply inputs_launcher/pkg/package_lc196.diff` exited 0 across six paths. No hunks needed refitting.

B196 and B119 are recorded in `docs/TODO_CONSOLIDATED.md:502` and `:424`. The earlier audit records the holdout scoring limit, dropped fold option and CLI documentation gap at `docs/CHAPTER_6_AUDIT.md:165-189,318`. The owner's 20-fold decision and the advisor's requested fixes are quoted in the brief. The input review records Q3, Q4, Q5 and finding 4 at `inputs_launcher/attack/X-B196-HOLDOUT_R1_GEMINI_REVIEW.md:41-65,100`. Before editing, I traced the trial clamp, one-row R² branches, both final-fit slices, the early CLI refusal and the two test assertions at the cited lines. The earlier six-path package and its evidence are recorded in `inputs_launcher/pkg/READY_lc196.md`. The separate landing proof is described in `CLAUDE.md:425-434` and `docs/PROOF_CORE_LIST.md:15-28`.

The original Gemini request, the external owner-ruling log and the SER8 cap wrapper are NOT CHECKED, outside the clone. Proof and scratch are in `/tmp/ld196.wYM7Al`. The test runner set a 5,859,375 KiB per-process virtual-memory limit, masked GPUs and ran one test file at a time. The compatibility runs used an import-only Optuna shim because native Optuna is unavailable. The shim provides no sampler or storage implementation.

## Brief points

| Point | Change and evidence |
|---|---|
| 1. Q4 | `meta_prediction_optimizer_anti_overfit.py:600-610` uses the existing window check and calculates the same final split as the fit at `:2941-2945,4384-4388`. The CLI refuses at `:5024-5036` before compare dispatch or the single-model fit. Both modes use exit 1 and the same B136 message template. The B136 tiny single-model case and the usable-window helper passed in both runs. WATCHER's default argv comparison exited 0 over 22 tokens after replacing only the run ID and timestamp values. The argv omits `--test-holdout`, so the parser supplies 0.2 at `:4833`. The 50-row floor at `agents/watcher_agent.py:268,318` yields at least 40 train+val rows. The WATCHER and dispatch source diff exited 0. |
| 2. Q3 | `meta_prediction_optimizer_anti_overfit.py:2891-2898` logs at Optuna setup, once per family optimizer run, using the effective count from the existing clamp at `:3402-3408`. The clamp still runs in the objective. The synthetic test at `tests/test_b196_compare_test_holdout.py:368` exercises trials 7 and 8, including 17 clamped folds and the boundary between 39 and 40 rows at 20 folds. `compare-evidence.py` exited 0 and matched all nine file hashes across three cases with and without the warning. These files cover the model coefficients, production sidecar, trial scores, study name and per-trial fit identity. The run uses real CPU linear fits and the production fold and sidecar paths, with a deterministic study double and synthetic checkpoint writer. |
| 3. Q5 | `tests/test_b196_compare_test_holdout.py:159-160` checks successful exits and all four families before the identity loop. At `:287-293`, the below-default test checks each child's receipt and all four archived sidecars. Both review faults passed their old tests and failed their strengthened tests. |
| 4. Planted faults | The six runtime plants each failed one selected test. The table records the exact selector and observation. |
| 5. Recorded lines and messages | The before and after runs are listed below with counts and limits. |
| 6. Runtime and dispatch | Measurements and the dispatch timeout are recorded in READY. |

## Cut table

The accepted edge cases reach the family entry sentinel. The refusals assert the B136 message, exit and absence of a family entry in both modes.

| Survivor rows | Share | Held out | Train+val | Final validation | Compare and single |
|---:|---|---:|---:|---:|---|
| 10 | `nextafter(0.1, 0)` | 0 | 10 | 2 | Exit 1, empty test split |
| 10 | `0.1` | 1 | 9 | 1 | Allowed |
| 10 | `nextafter(0.6, 0)` | 5 | 5 | 1 | Allowed |
| 10 | `0.6` | 6 | 4 | 0 | Exit 1, empty final split |
| 200 | `0.985` | 197 | 3 | 0 | Exit 1, empty final split |
| 200 | `0.995` | 199 | 1 | 0 | Exit 1, empty final split |
| 50 | `0.2` | 10 | 40 | 8 | Allowed |

The round delta keeps the share forwarding, split records, previous test changes and the two shipped B119 manifest defaults from LC196. Its production edits are the upper-end refusal and the warning. Its test edits are confined to `tests/test_b196_compare_test_holdout.py`.

## Planted faults

Commands were `bash "$scratch/test" -q tests/test_b196_compare_test_holdout.py::<selector>`. Each runtime plant returned exit 1 with one failed test. Each Q5 plant returned exit 0 with one passed test before strengthening, then exit 1 with one failed test.

| Fault | Selector | Observation | Log |
|---|---|---|---|
| Lower bound refuses a one-row test split | `test_holdout_cut_before_any_family[lower-allow-compare]` | The first allowed share exited 1 | `fault-lower-row.log` |
| Upper bound refuses five train+val rows | `test_holdout_cut_before_any_family[upper-allow-single]` | The last allowed share exited 1 | `fault-upper-row.log` |
| Compare starts the family runner ahead of preflight | `test_holdout_cut_before_any_family[upper-refuse-compare]` | The family-entry sentinel fired | `fault-late.log` |
| Command fault exits 3 | `test_holdout_cut_before_any_family[upper-refuse-single]` | Exit 3 failed the exit 1 assertion | `fault-exit-code.log` |
| Warning inside the trial loop | `test_single_row_fold_warning[39-20-1]` | Two lines failed the one-line assertion | `fault-per-trial.log` |
| Warning at exactly twice the effective folds | `test_single_row_fold_warning[40-20-0]` | The case with 40 rows emitted a warning | `fault-wrong-number.log` |
| Child holdout receipt requires a share above 0.2 | `test_requested_fraction_below_default` | Missing child receipt raised a key error | `q5-old-receipt.log`, `q5-new-receipt.log` |
| The precise compare request fails before any child | `test_precise_fraction_and_study_identity` | The exit 0 assertion failed on exit 1 | `q5-old-empty.log`, `q5-new-empty.log` |

## Test runs

The baseline for the round is LC196. The B196 command was `bash "$scratch/test" -q --basetemp "$scratch/warning-bases" tests/test_b196_compare_test_holdout.py`. The two warning failures point to the missing warning. The six upper-end failures reached the family entry sentinel without a refusal. The other tested cases passed before the production change.

| Test command or suite | Before | After |
|---|---|---|
| `tests/test_b196_compare_test_holdout.py` | Exit 1, 8 failed and 18 passed (`b196-red-final.log`) | Exit 0, 26 passed (`b196-green.log`) |
| `tests/test_why_report_flags.py` | Exit 0, 32 passed | Exit 0, 32 passed |
| `tests/test_step5_old_vmap_guard.py` | Exit 1, 4 passed and 29 failed | Exit 1, 4 passed and 29 failed |
| `tests/test_b136_step5_all_families_failed.py`, excluding the six C cases | Exit 1, 195 passed, 8 failed, 1 skipped, 6 deselected | Exit 1, 195 passed, 8 failed, 1 skipped, 6 deselected |
| `tests/test_b119_compare_k_folds.py` | Exit 0, 7 passed | Exit 0, 7 passed |
| `tests/test_b35_step2_pin_default.py` | Exit 0, 87 passed | Exit 0, 87 passed |
| `tests/test_s453a_b119_attack.py` | Exit 0, 10 passed | Exit 0, 10 passed |
| `tests/test_s463a_b119_attack.py` | Exit 0, 9 passed | Exit 0, 9 passed |
| `tests/test_s468a_b119_attack.py` | Exit 0, 17 passed and 1 xfailed | Exit 0, 17 passed and 1 xfailed |
| `tests/test_s477a_b119_attack.py` | Exit 0, 25 passed and 3 xfailed | Exit 0, 25 passed and 3 xfailed |
| `tests/test_s484a_b119_attack.py` | Exit 0, 17 passed | Exit 0, 17 passed |
| `tests/test_b119_attack_s548a.py` | Exit 0, 9 passed | Exit 0, 9 passed |
| `tests/attack_s331a/test_attack_s331a_b136.py` | Exit 0, 33 passed and 2 skipped | Exit 0, 33 passed and 2 skipped |
| `tests/test_b150_nn_nan_fill.py -k target_rows_named_on_both_paths` | Exit 0, 1 passed, 1 skipped, 22 deselected | Exit 0, 1 passed, 1 skipped, 22 deselected |
| `tests/test_b149_long_int_guard.py -k 'not valid_file_trains'` | Exit 0, 27 passed, 8 deselected | Exit 0, 27 passed, 8 deselected |
| `tests/test_b149_attack_s472a.py -k 'not endless_non_regular_file'` | Exit 1, 19 passed, 1 failed, 1 deselected, 1 xfailed | Exit 1, 19 passed, 1 failed, 1 deselected, 1 xfailed |
| `tests/test_b150_r2c_s481a.py -k 'fifo or warning_rule_unit'` | Exit 0, 3 passed, 10 deselected | Exit 0, 3 passed, 10 deselected |
| `tests/test_b150_fix_s512a.py -k b136_refusal` | Exit 0, 1 passed, 25 deselected | Exit 0, 1 passed, 25 deselected |
| `tests/test_b150_attack_s518a.py -k b136_target_kind` | Exit 0, 12 passed, 17 deselected | Exit 0, 12 passed, 17 deselected |

Commands and logs are in `$scratch/build`, `related`, `compat`, `extra` and `finish-test`. Baseline logs use `before2-`, `compat-before-`, `before-final-`, `before-extra-` and `before-filtered-`. The B150 refusal baseline retry is in `before-q4-b150-fix-retry.log` and includes the clone's source imports. The earlier baseline attempt failed to import two repository modules from its partial scratch tree.

Failure-ID comparisons exited 0 for vmap and B136. The vmap driver hits its open-spy error under this Python/NumPy combination on both snapshots. Its `G.default_vs_base` historical argv and artifact comparison passed on both. B136 retained the same eight baseline failures, including expected ijson wording on the available JSON fallback, and the six pipeline-driving C cases were deselected. The B149 attack retained the same strict XPASS for F4. An exploratory baseline included that suite's host-device metadata probe at `tests/test_b149_attack_s472a.py:174`; the paired comparison deselected it. The largest process peak recorded by the timed tests was 710,648 KiB in `b196-red-final.log`.

## Hand-landed paths and patch checks

- `meta_prediction_optimizer_anti_overfit.py` and `tests/test_b196_compare_test_holdout.py` carry this round's edits.
- `agent_manifests/reinforcement.json`, `tests/test_b136_step5_all_families_failed.py`, `tests/test_b35_step2_pin_default.py` and `tests/test_step5_old_vmap_guard.py` carry the input package bytes.
- `git apply --check --whitespace=error-all` and `git apply --whitespace=error-all` both exited 0 for each patch on its own baseline. The full patch also passed `git apply --cached --check --whitespace=error-all` on the scratch index read from `ebb6f68`. Each applied patch yielded six matching paths. Both reverse checks and `git diff --check HEAD` exited 0.

## READY

Whether Step 5 finishes within 360 minutes with 20 folds on real rows is unmeasured, and the first real Step 5 run will show it (`agents/watcher_agent.py:5372`).

The 120-minute default applies only to a hand-started `agents/watcher_dispatch.py` at line 929, which creates a `WatcherConfig` without the Step 5 timeout override (`agents/watcher_agent.py:452-460`).

The warning was verified on synthetic fits with deterministic study storage. Real Optuna persistence and timing were outside that run. The warning occurs once per family optimizer invocation, so a compare invocation can relay one line from each affected child.

| Changed file | SHA-256 |
|---|---|
| `agent_manifests/reinforcement.json` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` |
| `meta_prediction_optimizer_anti_overfit.py` | `be2d2490cf4e1b05ba2621ee038aa1f5daea1fd86b9549a107d5bcb7f444234a` |
| `tests/test_b136_step5_all_families_failed.py` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` |
| `tests/test_b35_step2_pin_default.py` | `58150a980b93e4a5e4c28e4dbc5f274faa6e302b325302488979e2b5d97d270c` |
| `tests/test_step5_old_vmap_guard.py` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` |
| `tests/test_b196_compare_test_holdout.py` | `d33065dc6a091a62b495da7c0da102c6d268e12f890c2c69981103d35451c7f9` |
| `docs/drafts/m1_b196_fix2_20261224/package_ld196.diff` | `7a90a8a53531bc8ebfd94e7c6ac4a761ecddfaf11988472bf7e05d719d49131b` |
| `docs/drafts/m1_b196_fix2_20261224/delta_since_lc196.diff` | `282cf96565997acea30d83525fd5ab590cb4b3927abfc52a871c84611ee86b5c` |
| `docs/drafts/m1_b196_fix2_20261224/READY_ld196.md` | Recorded in SHA256SUMS after finalizing the report. |
| `docs/drafts/m1_b196_fix2_20261224/SHA256SUMS` | Lists the other nine files. |
